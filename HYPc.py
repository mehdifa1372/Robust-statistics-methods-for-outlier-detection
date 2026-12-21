"""Compute breakdown point and efficiency for the hyperbolic loss."""
from ._hyp import calibration


def HYPc(c, v=1, *, k=4.5):
    """Return breakdown point, efficiency, and auxiliary HYP parameters."""
    if v != 1:
        raise NotImplementedError("HYP calibration is implemented for v=1")
    return calibration(c, k)
