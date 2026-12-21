"""Calibrate auxiliary parameters for the hyperbolic tangent loss."""
from ._hyp import HYPck as calibrate_hyp


def HYPck(c, k=4.5):
    """Return the auxiliary parameters A, B, and d for cutoff c and shape k."""
    return calibrate_hyp(c, k)
