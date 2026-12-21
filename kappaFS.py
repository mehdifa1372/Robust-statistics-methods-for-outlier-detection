"""Estimate von Mises–Fisher concentration from mean resultant length."""
import numpy as np
from scipy.special import ive


def kappaFS(r, p, newtonsteps=2):
    """Invert the vMF Bessel ratio ``I_(p/2)(kappa)/I_(p/2-1)(kappa)``.

    The Banerjee approximation initializes the estimate, followed by
    ``newtonsteps`` safeguarded Newton updates. Result shape matches ``r``.
    """
    values = np.asarray(r, dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("r must contain finite mean resultant lengths in [0, 1]")
    if isinstance(p, (bool, np.bool_)) or not np.isscalar(p) or int(p) != p or p < 2:
        raise ValueError("p must be an integer >= 2")
    if isinstance(newtonsteps, (bool, np.bool_)) or not np.isscalar(newtonsteps) or int(newtonsteps) != newtonsteps or newtonsteps < 0:
        raise ValueError("newtonsteps must be a nonnegative integer")
    p, newtonsteps = int(p), int(newtonsteps)
    rclip = np.minimum(values, 1 - 1e-10)
    estimate = rclip * (p - rclip**2) / (1 - rclip**2)
    initial = estimate.copy()
    order = p / 2 - 1
    for _ in range(newtonsteps):
        k = np.maximum(estimate, 1e-8)
        ratio = ive(order + 1, k) / ive(order, k)
        derivative = 1 - ratio**2 - ((p - 1) / k) * ratio
        updated = estimate - (ratio - rclip) / derivative
        estimate = np.where((updated > 0) & np.isfinite(updated), updated, initial)
    estimate = np.where(values == 0, 0.0, estimate)
    return float(estimate) if estimate.ndim == 0 else estimate
