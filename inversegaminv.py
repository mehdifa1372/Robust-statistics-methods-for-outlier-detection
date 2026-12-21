"""Evaluate inverse-gamma quantiles."""
from ._inverse_gamma import evaluate


def inversegaminv(p, a, b, nocheck=False):
    """Return the inverse-gamma quantile at probability ``p``."""
    return evaluate(p, a, b, "ppf")
