"""Find hyperbolic loss parameters for a target efficiency."""
from ._hyp import tune


def HYPeff(eff, v=1, *, k=4.5):
    """Return cutoff and auxiliary parameters for target efficiency."""
    if v != 1:
        raise NotImplementedError("HYP calibration is implemented for v=1")
    return tune(eff, "eff", k)
